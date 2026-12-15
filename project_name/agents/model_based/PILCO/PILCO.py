from typing import Any, NamedTuple

import flashbax as fbx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import optax

from project_name.agents.model_based.dynamics_models import make_dynamics_model
from project_name.agents.model_based.dynamics_models.moment_matching import rbf_moments, trig_moments
from project_name.agents.model_based.model_based_base import ModelBasedBase


class PILCOTrainState(NamedTuple):
    model_state: Any
    policy: Any
    buffer_state: Any
    env_steps: jnp.ndarray


class PILCOAgent(ModelBasedBase):
    resets_every_update = True

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        space = env.observation_space(env_params)
        periodic = getattr(env, "periodic_dim", None)
        periodic_O = np.zeros(self.obs_dim, dtype=bool) if periodic is None else np.asarray(periodic, dtype=bool)

        self.linear_dims, self.periodic_dims = np.flatnonzero(~periodic_O), np.flatnonzero(periodic_O)

        period_O = jnp.broadcast_to(jnp.asarray(space.high) - jnp.asarray(space.low), (self.obs_dim,))

        self.to_angle = 2.0 * jnp.pi / period_O[self.periodic_dims]
        self.num_features = self.obs_dim + len(self.periodic_dims)

        low_A = jnp.broadcast_to(jnp.asarray(self.action_space.low, dtype=jnp.float64), (self.action_dim,))
        high_A = jnp.broadcast_to(jnp.asarray(self.action_space.high, dtype=jnp.float64), (self.action_dim,))
        self.action_scale, self.action_bias = (high_A - low_A) / 2.0, (high_A + low_A) / 2.0

        # the model sees features in place of the obs so it has an extra input for each periodic dim
        self.model = make_dynamics_model("GaussianProcess", self.obs_dim, self.num_features + self.action_dim
                                         - self.obs_dim, agent_config, self.network_dtype, env, env_params)

        self.tx = optax.chain(optax.clip_by_global_norm(agent_config.POLICY_MAX_GRAD_NORM),
                              optax.adam(agent_config.POLICY_LR))

        self.reward_noise_QO = jrandom.normal(jrandom.key(0), (agent_config.REWARD_SAMPLES // 2, self.obs_dim))
        self.reward_noise_QO = jnp.concatenate([self.reward_noise_QO, -self.reward_noise_QO])

        self.steps_per_update = config.NUM_ENVS * config.NUM_INNER_STEPS
        self.buffer = fbx.make_item_buffer(max_length=max(config.TOTAL_TIMESTEPS, self.steps_per_update),
                                           min_length=1,
                                           sample_batch_size=1,
                                           add_sequences=True,
                                           add_batches=True)

    @staticmethod
    def adjust_run_config(config):
        config.NUM_ENVS = 1
        config.NUM_INNER_STEPS = config.AGENT_CONFIG.STEPS_PER_FIT

        return config

    def _init_policy(self, key):
        centre_key, target_key = jrandom.split(key)

        return {"centres": 0.5 * jrandom.normal(centre_key, (self.agent_config.NUM_BASIS, self.num_features)),
                "targets": 0.1 * jrandom.normal(target_key, (self.agent_config.NUM_BASIS, self.action_dim)),
                "log_lengthscale": jnp.zeros((self.action_dim, self.num_features))}

    def create_train_state(self, key):
        model_key, policy_key = jrandom.split(key)
        item = {"obs": jnp.zeros(self.num_features), "action": jnp.zeros(self.action_dim),
                "delta_obs": jnp.zeros(self.obs_dim)}

        train_state = PILCOTrainState(model_state=self.model.init(model_key),
                                      policy=self._init_policy(policy_key),
                                      buffer_state=self.buffer.init(item),
                                      env_steps=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def _features(self, obs_BO):
        angle_BP = obs_BO[..., self.periodic_dims] * self.to_angle

        return jnp.concatenate([obs_BO[..., self.linear_dims], jnp.sin(angle_BP), jnp.cos(angle_BP)], axis=-1)

    def _feature_moments(self, mean_O, cov_OO):
        num_linear = len(self.linear_dims)

        trig_mean, trig_cov, trig_gain = trig_moments(mean_O[self.periodic_dims] * self.to_angle,
                                                      cov_OO[np.ix_(self.periodic_dims, self.periodic_dims)]
                                                      * jnp.outer(self.to_angle, self.to_angle))

        gain_OF = jnp.zeros((self.obs_dim, self.num_features)).at[self.linear_dims, np.arange(num_linear)].set(1.0)
        gain_OF = gain_OF.at[self.periodic_dims, num_linear:].set(self.to_angle[:, None] * trig_gain)
        cov_FF = (gain_OF.T @ cov_OO @ gain_OF).at[num_linear:, num_linear:].set(trig_cov)

        return jnp.concatenate([mean_O[self.linear_dims], trig_mean]), cov_FF, gain_OF

    def _policy_weights(self, policy):
        def _weights(lengthscale_F, target_B):
            scaled_BF = policy["centres"] / lengthscale_F
            gram_BB = jnp.exp(-0.5 * jnp.square(scaled_BF[:, None] - scaled_BF[None]).sum(axis=-1))

            return jnp.linalg.solve(gram_BB + self.agent_config.POLICY_NOISE ** 2 * jnp.eye(gram_BB.shape[0]), target_B)

        return jax.vmap(_weights, in_axes=(0, 1))(jnp.exp(policy["log_lengthscale"]), policy["targets"])

    def _action(self, policy, features_BF):
        weights_AB = self._policy_weights(policy)
        lengthscale_A11F = jnp.exp(policy["log_lengthscale"])[:, None, None]

        scaled_ABBF = (features_BF[:, None] - policy["centres"]) / lengthscale_A11F

        raw_AB = jnp.einsum("abc,ac->ab", jnp.exp(-0.5 * jnp.square(scaled_ABBF).sum(axis=-1)), weights_AB)

        return self.action_bias + self.action_scale * jnp.sin(raw_AB.T)

    def _action_moments(self, policy, weights_AB, mean_F, cov_FF):
        raw_mean_A, raw_cov_AA, raw_gain_FA, _ = rbf_moments(policy["centres"], weights_AB,
                                                             jnp.exp(policy["log_lengthscale"]),
                                                             jnp.ones(self.action_dim), mean_F, cov_FF)

        mean_2A, cov_2A2A, gain_A2A = trig_moments(raw_mean_A, raw_cov_AA)

        sin = slice(0, self.action_dim)

        return (self.action_bias + self.action_scale * mean_2A[sin],
                cov_2A2A[sin, sin] * jnp.outer(self.action_scale, self.action_scale),
                raw_gain_FA @ gain_A2A[:, sin] * self.action_scale)

    def _propagate(self, model_state, policy, weights_AB, mean_O, cov_OO):
        mean_F, cov_FF, gain_OF = self._feature_moments(mean_O, cov_OO)
        mean_A, cov_AA, gain_FA = self._action_moments(policy, weights_AB, mean_F, cov_FF)
        cross_FA = cov_FF @ gain_FA

        delta_O, delta_cov_OO, gain_FPAO = self.model.predict_moments(model_state,
                                                                      jnp.concatenate([mean_F, mean_A]),
                                                                      jnp.block([[cov_FF, cross_FA],
                                                                                 [cross_FA.T, cov_AA]]))

        cross_OO = cov_OO @ jnp.concatenate([gain_OF, gain_OF @ gain_FA], axis=1) @ gain_FPAO
        next_cov_OO = cov_OO + delta_cov_OO + cross_OO + cross_OO.T

        return mean_O + delta_O, (next_cov_OO + next_cov_OO.T) / 2, mean_A

    def _expected_reward(self, mean_O, action_A, next_mean_O, next_cov_OO):
        chol_OO = jnp.linalg.cholesky(next_cov_OO + 1e-8 * jnp.eye(self.obs_dim))
        state = self.env.get_state(self.env.apply_delta_obs(mean_O, jnp.zeros(self.obs_dim), self.env_params),
                                   self.env_params)

        def _reward_and_done(noise_O):
            nobs_O = self.env.apply_delta_obs(next_mean_O, chol_OO @ noise_O, self.env_params)

            return self.env.reward_and_done_function(action_A, state, self.env.get_state(nobs_O, self.env_params),
                                                     self.env_params)

        def _likelihood_ratio(noise_O):
            delta_O = jax.lax.stop_gradient(next_mean_O + chol_OO @ noise_O) - next_mean_O
            log_prob = (-0.5 * jnp.square(jax.scipy.linalg.solve_triangular(chol_OO, delta_O, lower=True)).sum()
                        - jnp.log(jnp.diag(chol_OO)).sum())

            return jnp.exp(log_prob - jax.lax.stop_gradient(log_prob))

        reward_Q, terminated_Q = jax.vmap(_reward_and_done)(self.reward_noise_QO)
        terminated = jnp.where(terminated_Q, jax.vmap(_likelihood_ratio)(self.reward_noise_QO), 0.0).mean()

        return reward_Q.mean(), terminated

    def _expected_return(self, policy, model_state, start_BO):
        weights_AB = self._policy_weights(policy)

        @jax.checkpoint  # the kernel matrices of every step did not fit in memory
        def _step(carry, _):
            mean_O, cov_OO, alive = carry
            next_mean_O, next_cov_OO, action_A = self._propagate(model_state, policy, weights_AB, mean_O, cov_OO)
            reward, terminated = self._expected_reward(mean_O, action_A, next_mean_O, next_cov_OO)

            return (next_mean_O, next_cov_OO, alive * (1.0 - terminated)), alive * reward

        def _rollout(start_O):
            carry = (start_O, self.agent_config.START_STD ** 2 * jnp.eye(self.obs_dim), 1.0)

            return jax.lax.scan(_step, carry, None, self.agent_config.HORIZON)[1].sum()

        return jax.vmap(_rollout)(start_BO).mean()

    def _improve_policy(self, policy, model_state, key):
        start_key, restart_key = jrandom.split(key)

        start_BO, _ = jax.vmap(self.env.reset, in_axes=(None, 0))(
            self.env_params, jrandom.split(start_key, self.agent_config.NUM_STARTS))

        start_BO = start_BO.astype(jnp.float64)

        def _optimise(policy):
            def _step(carry, _):
                policy, opt_state, best_policy, best_return = carry
                value, grads = jax.value_and_grad(self._expected_return)(policy, model_state, start_BO)
                improved = value > best_return  # False for a NaN
                best_policy = jax.tree.map(lambda new, old: jnp.where(improved, new, old), policy, best_policy)
                updates, opt_state = self.tx.update(jax.tree.map(lambda x: jnp.nan_to_num(-x), grads), opt_state)

                return (optax.apply_updates(policy, updates), opt_state, best_policy,
                        jnp.where(improved, value, best_return)), None

            carry = (policy, self.tx.init(policy), policy, -jnp.inf)

            return jax.lax.scan(_step, carry, None, self.agent_config.POLICY_STEPS)[0][2:]

        restarts = jax.vmap(self._init_policy)(jrandom.split(restart_key, self.agent_config.NUM_RESTARTS))
        candidates = jax.tree.map(lambda x, y: jnp.concatenate([x[None], y]), policy, restarts)
        policies, returns = jax.lax.map(_optimise, candidates)
        best = jnp.argmax(returns)

        return jax.tree.map(lambda x: x[best], policies), returns[best]

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        uniform_NA = self.action_bias + self.action_scale * jrandom.uniform(key, (obs_NO.shape[0], self.action_dim),
                                                                            minval=-1.0, maxval=1.0)
        warming_up = (train_state.env_steps < self.agent_config.LEARNING_STARTS) & (not deterministic)
        action_NA = jnp.where(warming_up, uniform_NA, self._action(train_state.policy, self._features(obs_NO)))

        return mem_state, action_NA.astype(self.action_space.dtype)

    def update(self, train_state, mem_state, traj_batch_LN, key):
        model_key, policy_key = jrandom.split(key)
        items = {"obs": self._features(traj_batch_LN.obs), "action": traj_batch_LN.action,
                 "delta_obs": traj_batch_LN.delta_obs}
        items = jax.tree.map(lambda x: x.reshape((1, self.steps_per_update, -1)).astype(jnp.float64), items)
        buffer_state = self.buffer.add(train_state.buffer_state, items)

        model_state, info = self.model.fit(train_state.model_state, self.buffer, buffer_state, model_key)
        policy, expected_return = self._improve_policy(train_state.policy, model_state, policy_key)

        return (PILCOTrainState(model_state, policy, buffer_state, train_state.env_steps + self.steps_per_update),
                mem_state, {**info, "expected_return": expected_return})
