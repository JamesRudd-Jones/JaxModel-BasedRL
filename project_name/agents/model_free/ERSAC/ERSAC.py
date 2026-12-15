from typing import Any, NamedTuple

import flashbax as fbx
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.model_free.ERSAC.network import ActorCritic
from project_name.agents.model_free.ERSAC.network import RewardNet
from project_name.agents.model_free.model_free_base import ModelFreeBase
from project_name import utils


class ERSACTrainState(NamedTuple):
    ac_state: TrainState
    ens_state: TrainState
    prior_params: Any
    tau_state: TrainState | None  # {"log_tau": scalar}, None when tau is not learned
    buffer_state: Any
    reward_sq: jnp.ndarray
    num_updates: jnp.ndarray


def soft_vtrace(reward_LN, value_LN, next_value_LN, entropy_term_LN, log_rho_LN, terminated_LN, done_LN,
                gamma: float, td_lambda: float, rho_clip: float = 1.0, c_clip: float = 1.0):
    """
    V-trace(lambda) on the soft rewards r_t - entropy_term_t, entropy_term = tau log pi(a | s) so the entropy is calced
    for every step
    """
    dtype = value_LN.dtype
    ratio_LN = jnp.exp(log_rho_LN)
    rho_LN = jnp.minimum(rho_clip, ratio_LN)
    c_LN = jnp.minimum(c_clip, ratio_LN)

    def _step(next_v_N, inputs):
        reward_N, value_N, next_value_N, entropy_term_N, rho_N, c_N, terminated_N, done_N = inputs
        discount_N = gamma * (1.0 - terminated_N)
        lambda_N = td_lambda * (1.0 - done_N)
        delta_N = reward_N - entropy_term_N + discount_N * next_value_N - value_N
        v_N = value_N + rho_N * delta_N + discount_N * lambda_N * c_N * (next_v_N - next_value_N)
        k_N = reward_N + discount_N * ((1.0 - lambda_N) * next_value_N + lambda_N * next_v_N)

        return v_N, (v_N, k_N)

    _, (v_LN, k_LN) = jax.lax.scan(_step,
                                   next_value_LN[-1],
                                   (reward_LN, value_LN, next_value_LN, entropy_term_LN, rho_LN, c_LN,
                                    terminated_LN.astype(dtype), done_LN.astype(dtype)),
                                   reverse=True)

    return v_LN, k_LN


class ERSACAgent(ModelFreeBase):
    learns_tau = True

    @staticmethod
    def adjust_run_config(config):
        config.NUM_INNER_STEPS = config.AGENT_CONFIG.ROLLOUT_LENGTH

        return config

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.network = ActorCritic(num_action_choices=self.num_action_choices,
                                   hidden_size=agent_config.HIDDEN_SIZE,
                                   dtype=self.network_dtype)
        self.reward_net = RewardNet(hidden_size=agent_config.ENSEMBLE_HIDDEN_SIZE, dtype=self.network_dtype)

        self.tx = optax.chain(optax.clip_by_global_norm(agent_config.MAX_GRAD_NORM), optax.adam(agent_config.LR))
        self.ensemble_tx = optax.adam(agent_config.ENSEMBLE_LR)

        if self.learns_tau:
            self.tau_tx = optax.adam(agent_config.TAU_LR)
            self.log_tau_min = jnp.log(agent_config.TAU_MIN)
            self.log_tau_max = jnp.log(agent_config.TAU_MAX)

        if config.NUM_ENVS % agent_config.NUM_GRAD_STEPS != 0:
            raise ValueError(f"NUM_ENVS = {config.NUM_ENVS} does not split into {agent_config.NUM_GRAD_STEPS} gradient "
                             f"steps of whole sequences")

        self.online_per_step = config.NUM_ENVS // agent_config.NUM_GRAD_STEPS
        fraction = agent_config.REPLAY_FRACTION
        self.replay_per_step = round(self.online_per_step * fraction / (1.0 - fraction))

        if self.replay_per_step > 0:
            capacity = max(agent_config.REPLAY_BUFFER_SIZE // config.NUM_INNER_STEPS, config.NUM_ENVS)
            self.buffer = fbx.make_prioritised_item_buffer(max_length=capacity,
                                                           min_length=1,
                                                           sample_batch_size=self.replay_per_step,
                                                           add_sequences=True,
                                                           add_batches=True,
                                                           priority_exponent=agent_config.PRIORITY_EXPONENT)

    def create_train_state(self, key):
        ac_key, member_key, prior_key = jrandom.split(key, 3)
        obs_1O = jnp.zeros((1, self.obs_dim), dtype=self.network_dtype)
        onehot_1C = jnp.zeros((1, self.num_action_choices), dtype=self.network_dtype)

        def _init_heads(head_key):
            ensemble_keys = jrandom.split(head_key, self.agent_config.NUM_ENSEMBLE)
            return jax.vmap(self.reward_net.init, in_axes=(0, None, None))(ensemble_keys, obs_1O, onehot_1C)

        tau_state = None
        if self.learns_tau:
            tau_state = TrainState.create(apply_fn=None,
                                          params={"log_tau": jnp.log(jnp.asarray(self.agent_config.INIT_TAU,
                                                                                 dtype=self.network_dtype))},
                                          tx=self.tau_tx)

        train_state = ERSACTrainState(ac_state=TrainState.create(apply_fn=self.network.apply,
                                                                 params=self.network.init(ac_key, obs_1O),
                                                                 tx=self.tx),
                                      ens_state=TrainState.create(apply_fn=None,
                                                                  params=_init_heads(member_key),
                                                                  tx=self.ensemble_tx),
                                      prior_params=_init_heads(prior_key),
                                      tau_state=tau_state,
                                      buffer_state=self.buffer.init(self._example_sequence())
                                      if self.replay_per_step > 0 else None,
                                      reward_sq=jnp.zeros((), dtype=self.network_dtype),
                                      num_updates=jnp.zeros((), dtype=jnp.int32))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def init_memory(self, num_envs):
        return utils.MemoryState(hstate=jnp.zeros((num_envs, 1)),
                                 extras={"log_prob": jnp.zeros(num_envs, dtype=self.network_dtype)})

    def _env_action(self, action_N):
        return action_N[:, None].astype(self.action_space.dtype)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        pi, _ = train_state.ac_state.apply_fn(train_state.ac_state.params, obs_NO)
        action_N = pi.mode() if deterministic else pi.sample(seed=key)
        mem_state = mem_state._replace(extras={"log_prob": pi.log_prob(action_N).astype(self.network_dtype)})

        return mem_state, self._env_action(action_N)

    def _ensemble_rewards(self, ens_params, prior_params, obs_BO, onehot_BC):
        def _heads(params):
            return jax.vmap(self.reward_net.apply, in_axes=(0, None, None))(params, obs_BO, onehot_BC)

        return _heads(ens_params) + self.agent_config.PRIOR_SCALE * _heads(prior_params)

    def _sigma(self, train_state, obs_BO):
        num_obs, num_choices = obs_BO.shape[0], self.num_action_choices
        obs_BTCO = jnp.repeat(obs_BO, num_choices, axis=0)
        onehot_BTCC = jnp.tile(jnp.eye(num_choices, dtype=self.network_dtype), (num_obs, 1))
        rewards_UBTC = self._ensemble_rewards(train_state.ens_state.params, train_state.prior_params, obs_BTCO,
                                              onehot_BTCC)

        return self.agent_config.UNCERTAINTY_SCALE * rewards_UBTC.std(axis=0).reshape(num_obs, num_choices)

    def _update_ensemble(self, train_state, obs_BO, action_B, reward_B, noise_BU):
        onehot_BC = jax.nn.one_hot(action_B, self.num_action_choices, dtype=self.network_dtype)
        target_UB = reward_B[None] + noise_BU.T

        def _loss(ens_params):
            prediction_UB = self._ensemble_rewards(ens_params, train_state.prior_params, obs_BO, onehot_BC)
            return 0.5 * jnp.square(prediction_UB - target_UB).mean(axis=1).sum()

        loss, grads = jax.value_and_grad(_loss)(train_state.ens_state.params)

        return train_state._replace(ens_state=train_state.ens_state.apply_gradients(grads=grads)), loss

    def _tau(self, train_state):
        return jnp.exp(train_state.tau_state.params["log_tau"])

    def _bonus(self, sigma_B, tau):
        return jnp.square(sigma_B) / (2.0 * tau)

    def _value_entropy_weight(self, tau):
        return tau

    def _entropy_regulariser(self, pi, sigma_BC, tau):
        return tau * pi.entropy().mean()

    def _update_tau(self, train_state, sigma_B, entropy):
        mean_sigma_sq = jnp.square(sigma_B).mean()

        def _loss(tau_params):
            tau = jnp.exp(tau_params["log_tau"])
            return mean_sigma_sq / (2.0 * tau) + tau * entropy

        loss, grads = jax.value_and_grad(_loss)(train_state.tau_state.params)
        tau_state = train_state.tau_state.apply_gradients(grads=grads)
        tau_state = tau_state.replace(params={"log_tau": jnp.clip(tau_state.params["log_tau"],
                                                                  self.log_tau_min, self.log_tau_max)})

        return train_state._replace(tau_state=tau_state), {"tau_loss": loss}

    def _example_sequence(self):
        num_steps, dtype = self.config.NUM_INNER_STEPS, self.network_dtype
        return {"obs": jnp.zeros((num_steps, self.obs_dim), dtype=dtype),
                "action": jnp.zeros(num_steps, dtype=jnp.int32),
                "reward": jnp.zeros(num_steps, dtype=dtype),
                "terminated": jnp.zeros(num_steps, dtype=bool),
                "done": jnp.zeros(num_steps, dtype=bool),
                "next_obs": jnp.zeros((num_steps, self.obs_dim), dtype=dtype),
                "behaviour_log_prob": jnp.zeros(num_steps, dtype=dtype),
                "noise": jnp.zeros((num_steps, self.agent_config.NUM_ENSEMBLE), dtype=dtype),
                }

    def _rollout_sequences(self, traj_batch_LN, key):
        num_steps, num_envs = traj_batch_LN.reward.shape
        sequences_LN = {"obs": traj_batch_LN.obs,
                        "action": traj_batch_LN.action.reshape(num_steps, num_envs),
                        "reward": traj_batch_LN.reward,
                        "terminated": traj_batch_LN.terminated,
                        "done": traj_batch_LN.done,
                        "next_obs": traj_batch_LN.next_obs,
                        "behaviour_log_prob": traj_batch_LN.mem_state.extras["log_prob"],
                        "noise": self.agent_config.REWARD_NOISE * jrandom.normal(
                            key, (num_steps, num_envs, self.agent_config.NUM_ENSEMBLE)),
                        }

        return jax.tree.map(lambda x, ex: jnp.swapaxes(x, 0, 1).astype(ex.dtype), sequences_LN,
                            self._example_sequence())

    def _learn(self, train_state, sequences_BL):
        agent_config = self.agent_config
        batch_LB = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), sequences_BL)
        num_steps, batch_size = batch_LB["reward"].shape

        def _flat(x):
            return x.reshape((num_steps * batch_size,) + x.shape[2:])

        obs_LTBO, action_LTB, reward_LTB = _flat(batch_LB["obs"]), _flat(batch_LB["action"]), _flat(batch_LB["reward"])
        params = train_state.ac_state.params
        tau = self._tau(train_state) if self.learns_tau else None

        sigma_LTBC = self._sigma(train_state, obs_LTBO)
        sigma_LTB = jnp.take_along_axis(sigma_LTBC, action_LTB[:, None], axis=-1).squeeze(-1)
        pi, value_LTB = self.network.apply(params, obs_LTBO)
        log_prob_LTB = pi.log_prob(action_LTB)
        log_rho_LTB = log_prob_LTB - _flat(batch_LB["behaviour_log_prob"])
        next_value_LB = self.network.apply(params, batch_LB["next_obs"])[1]

        def _unflat(x):
            return x.reshape(num_steps, batch_size)

        v_LB, k_LB = soft_vtrace(_unflat(reward_LTB + self._bonus(sigma_LTB, tau)),
                                 _unflat(value_LTB),
                                 next_value_LB,
                                 _unflat(self._value_entropy_weight(tau) * log_prob_LTB),
                                 _unflat(log_rho_LTB),
                                 batch_LB["terminated"],
                                 batch_LB["done"],
                                 agent_config.GAMMA,
                                 agent_config.TD_LAMBDA,
                                 agent_config.RHO_CLIP,
                                 agent_config.C_CLIP)
        target_LTB = v_LB.reshape(-1)
        advantage_LTB = jnp.minimum(agent_config.RHO_CLIP, jnp.exp(log_rho_LTB)) * (k_LB.reshape(-1) - value_LTB)

        def _loss_fn(params):
            pi, value_LTB = self.network.apply(params, obs_LTBO)
            policy_loss = -(pi.log_prob(action_LTB) * advantage_LTB).mean()
            entropy_bonus = self._entropy_regulariser(pi, sigma_LTBC, tau)
            value_loss = jnp.square(value_LTB - target_LTB).mean()

            return policy_loss - entropy_bonus + agent_config.VF_COEF * value_loss, {"policy_loss": policy_loss,
                                                                                    "entropy_bonus": entropy_bonus,
                                                                                    "value_loss": value_loss,
                                                                                    "entropy": pi.entropy().mean()}

        grads, info = jax.grad(_loss_fn, has_aux=True)(params)
        train_state = train_state._replace(ac_state=train_state.ac_state.apply_gradients(grads=grads))

        if self.learns_tau:
            train_state, tau_info = self._update_tau(train_state, sigma_LTB, pi.entropy().mean())
            info = {**info, **tau_info, "tau": self._tau(train_state)}

        train_state, ensemble_loss = self._update_ensemble(train_state, obs_LTBO, action_LTB, reward_LTB,
                                                           _flat(batch_LB["noise"]))

        info = {**info,
                "ensemble_loss": ensemble_loss,
                "sigma_mean": sigma_LTB.mean(),
                "bonus_mean": self._bonus(sigma_LTB, tau).mean(),
                "importance_ratio_mean": jnp.exp(log_rho_LTB).mean(),
                "explained_variance": 1.0 - (target_LTB - value_LTB).var() / (target_LTB.var() + 1e-8),
                }
        priority_B = jnp.abs(v_LB - _unflat(value_LTB)).mean(axis=0) + 1e-6

        return train_state, info, priority_B

    def _scale_rewards(self, train_state, traj_batch_LN):
        num_updates = train_state.num_updates + 1
        batch_sq = jnp.square(traj_batch_LN.reward).mean().astype(self.network_dtype)
        reward_sq = train_state.reward_sq + (batch_sq - train_state.reward_sq) / num_updates
        scale = jnp.maximum(jnp.sqrt(reward_sq), 1.0)

        return (train_state._replace(reward_sq=reward_sq, num_updates=num_updates),
                traj_batch_LN._replace(reward=traj_batch_LN.reward / scale))

    def update(self, train_state, mem_state, traj_batch_LN, key):
        noise_key, sample_key = jrandom.split(key)
        train_state, traj_batch_LN = self._scale_rewards(train_state, traj_batch_LN)
        sequences_NL = self._rollout_sequences(traj_batch_LN, noise_key)
        replay = self.replay_per_step > 0

        if replay:
            train_state = train_state._replace(buffer_state=self.buffer.add(
                train_state.buffer_state, jax.tree.map(lambda x: jnp.expand_dims(x, 0), sequences_NL)))

        online_GnL = jax.tree.map(lambda x: x.reshape((self.agent_config.NUM_GRAD_STEPS, self.online_per_step)
                                                      + x.shape[1:]), sequences_NL)

        def _grad_step(train_state, inputs):
            online_nL, step_key = inputs

            if not replay:
                train_state, info, _ = self._learn(train_state, online_nL)
                return train_state, info

            sample = self.buffer.sample(train_state.buffer_state, step_key)
            sequences_BL = jax.tree.map(lambda x, y: jnp.concatenate((x, y)), online_nL, sample.experience)
            train_state, info, priority_B = self._learn(train_state, sequences_BL)
            buffer_state = self.buffer.set_priorities(train_state.buffer_state, sample.indices,
                                                      priority_B[self.online_per_step:])

            return train_state._replace(buffer_state=buffer_state), info

        train_state, info_G = jax.lax.scan(_grad_step, train_state,
                                           (online_GnL, jrandom.split(sample_key, self.agent_config.NUM_GRAD_STEPS)))

        return train_state, mem_state, {name: value.mean() for name, value in info_G.items()}
