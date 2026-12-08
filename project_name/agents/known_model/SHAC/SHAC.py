from typing import Any, NamedTuple

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax

from project_name.agents.known_model.known_model_base import KnownModelBase
from project_name.agents.known_model.SHAC.network import Actor
from project_name.agents.known_model.SHAC.network import Critic
from project_name import utils


class SHACTrainState(NamedTuple):
    actor_state: TrainState
    critic_state: utils.TrainStateExt
    env_state_N: Any
    obs_NO: jnp.ndarray


def td_lambda_targets(reward_LN, next_value_LN, done_LN, gamma: float, lam: float):
    """
    G_t = r_t + gamma ((1 - lam_t) V_t+1 + lam_t G_t+1) with lam_t = 0 on done steps and V_t+1 already zero on
    terminated ones, so the last step and every episode end bootstrap fully from V(real next obs)
    """
    def step(next_return_N, inputs):
        reward_N, next_value_N, done_N = inputs
        lam_N = lam * (1.0 - done_N)
        return_N = reward_N + gamma * ((1.0 - lam_N) * next_value_N + lam_N * next_return_N)

        return return_N, return_N

    _, return_LN = jax.lax.scan(step, next_value_LN[-1], (reward_LN, next_value_LN, done_LN.astype(reward_LN.dtype)),
                                reverse=True)

    return return_LN


def short_horizon_returns(reward_LN, next_value_LN, done_LN, gamma: float):
    """
    SHAC's actor objective per step: discounted reward since the segment started plus gamma^k V(real next obs), counted
    where an episode ends inside the window and at the window's last step. Returns (returns_LN, counted_LN)
    """
    def step(carry, inputs):
        acc_N, discount_N = carry
        reward_N, next_value_N, done_N = inputs
        acc_N = acc_N + discount_N * reward_N
        discount_N = discount_N * gamma
        return_N = acc_N + discount_N * next_value_N

        return (jnp.where(done_N, 0.0, acc_N), jnp.where(done_N, 1.0, discount_N)), return_N

    init = (jnp.zeros_like(reward_LN[0]), jnp.ones_like(reward_LN[0]))
    _, return_LN = jax.lax.scan(step, init, (reward_LN, next_value_LN, done_LN))
    counted_LN = done_LN.at[-1].set(True)

    return return_LN, counted_LN


class SHACAgent(KnownModelBase):
    trains = True

    @staticmethod
    def adjust_run_config(config):
        config.NUM_INNER_STEPS = config.AGENT_CONFIG.HORIZON

        return config

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)

        self.actor = Actor(action_dim=self.action_dim,
                           hidden_size=self.agent_config.HIDDEN_SIZE,
                           init_log_std=self.agent_config.INIT_LOG_STD,
                           dtype=self.network_dtype)
        self.critic = Critic(hidden_size=self.agent_config.HIDDEN_SIZE, dtype=self.network_dtype)

        def lr(init_lr):
            return optax.linear_schedule(init_lr, self.agent_config.FINAL_LR, config.NUM_UPDATES)

        # skips a step whose gradient is not finite  # TODO is this okay though if all steps have non finite gradients?
        self.actor_tx = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(self.agent_config.GRAD_NORM),
                                                          optax.adam(lr(self.agent_config.ACTOR_LR),
                                                                     b1=self.agent_config.BETA1,
                                                                     b2=self.agent_config.BETA2)),
                                              max_consecutive_errors=config.NUM_UPDATES)
        self.critic_tx = optax.adam(lr(self.agent_config.CRITIC_LR), b1=self.agent_config.BETA1, b2=self.agent_config.BETA2)

        low_A = jnp.broadcast_to(jnp.asarray(self.action_space.low, dtype=self.network_dtype), (self.action_dim,))
        high_A = jnp.broadcast_to(jnp.asarray(self.action_space.high, dtype=self.network_dtype), (self.action_dim,))
        self.action_scale = (high_A - low_A) / 2.0
        self.action_bias = (high_A + low_A) / 2.0

        self.num_envs = config.NUM_ENVS
        self.horizon = config.NUM_INNER_STEPS
        self.minibatch_size = self.num_envs * self.horizon // self.agent_config.NUM_BATCH

    def create_train_state(self, key):
        actor_key, critic_key, reset_key = jrandom.split(key, 3)
        obs_BO = jnp.zeros((1, self.obs_dim), dtype=self.network_dtype)
        critic_params = self.critic.init(critic_key, obs_BO)
        obs_NO, env_state_N = jax.vmap(self.env.reset, in_axes=(None, 0))(self.env_params,
                                                                           jrandom.split(reset_key, self.num_envs))

        train_state = SHACTrainState(actor_state=TrainState.create(apply_fn=self.actor.apply,
                                                                   params=self.actor.init(actor_key, obs_BO),
                                                                   tx=self.actor_tx),
                                     critic_state=utils.TrainStateExt.create(apply_fn=self.critic.apply,
                                                                             params=critic_params,
                                                                             target_params=critic_params,
                                                                             tx=self.critic_tx),
                                     env_state_N=env_state_N,
                                     obs_NO=obs_NO)

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def _action(self, actor_params, obs_NO, key, deterministic=False):
        mean_NA, log_std_NA = self.actor.apply(actor_params, obs_NO)
        noise_NA = jrandom.normal(key, mean_NA.shape, dtype=mean_NA.dtype)
        u_NA = mean_NA if deterministic else mean_NA + jnp.exp(log_std_NA) * noise_NA

        return jnp.tanh(u_NA) * self.action_scale + self.action_bias

    def policy(self, train_state, mem_state, obs_NO, env_state_N, key, deterministic=False):
        action_NA = self._action(train_state.actor_state.params, obs_NO, key, deterministic)

        return mem_state, action_NA.astype(self.action_space.dtype)

    def _rollout(self, actor_params, target_params, env_state_N, obs_NO, key):
        def step(carry, step_key):
            env_state_N, obs_NO = carry
            act_key, env_key = jrandom.split(step_key)
            action_NA = self._action(actor_params, obs_NO, act_key)
            nobs_NO, _, nenv_state_N, reward_N, done_N, info = jax.vmap(self.env.step, in_axes=(0, 0, None, 0))(
                action_NA, env_state_N, self.env_params, jrandom.split(env_key, self.num_envs))

            if self.agent_config.CRITIC:
                next_value_N = self.critic.apply(target_params, info["real_next_obs"])
                next_value_N = jnp.where(info["terminated"], 0.0, next_value_N)

            else:
                next_value_N = jnp.zeros_like(reward_N)

            outputs = {"obs": obs_NO,
                       "reward": reward_N,
                       "next_value": next_value_N.astype(reward_N.dtype),
                       "done": done_N,
                       "finished": info["returned_episode"],
                       "episode_return": info["returned_episode_returns"],
                       }

            return (nenv_state_N, nobs_NO), outputs

        return jax.lax.scan(step, (env_state_N, obs_NO), jrandom.split(key, self.horizon))

    def actor_loss(self, actor_params, train_state, key):
        (env_state_N, obs_NO), traj_LN = self._rollout(actor_params, train_state.critic_state.target_params,
                                                       train_state.env_state_N, train_state.obs_NO, key)
        return_LN, counted_LN = short_horizon_returns(traj_LN["reward"], traj_LN["next_value"], traj_LN["done"],
                                                      self.agent_config.GAMMA)
        loss = -jnp.where(counted_LN, return_LN, 0.0).sum() / (self.horizon * self.num_envs)

        return loss, (env_state_N, obs_NO, traj_LN)

    def fit(self, train_state, key):
        rollout_key, critic_key = jrandom.split(key)
        actor_state, critic_state = train_state.actor_state, train_state.critic_state

        (actor_loss, (env_state_N, obs_NO, traj_LN)), actor_grads = jax.value_and_grad(self.actor_loss, has_aux=True)(
            actor_state.params, train_state, rollout_key)
        actor_state = actor_state.apply_gradients(grads=actor_grads)
        traj_LN = jax.lax.stop_gradient(traj_LN)
        env_state_N, obs_NO = jax.lax.stop_gradient((env_state_N, obs_NO))

        num_finished = traj_LN["finished"].sum()
        info = {"actor_loss": actor_loss,
                "grad_norm": optax.global_norm(actor_grads),
                "episodes_finished": num_finished,
                "episode_return": jnp.where(num_finished > 0,
                                            jnp.where(traj_LN["finished"], traj_LN["episode_return"], 0.0).sum()
                                            / jnp.maximum(num_finished, 1),
                                            jnp.nan),
                }

        if self.agent_config.CRITIC:
            target_LN = td_lambda_targets(traj_LN["reward"], traj_LN["next_value"], traj_LN["done"],
                                          self.agent_config.GAMMA, self.agent_config.LAMBDA)
            obs_LTNO = traj_LN["obs"].reshape(-1, self.obs_dim)
            target_LTN = target_LN.reshape(-1)

            def _critic_loss(critic_params, obs_BO, target_B):
                return ((critic_state.apply_fn(critic_params, obs_BO) - target_B) ** 2).mean()

            def _minibatch(critic_state, idx_B):
                loss, grads = jax.value_and_grad(_critic_loss)(critic_state.params, obs_LTNO[idx_B], target_LTN[idx_B])

                return critic_state.apply_gradients(grads=grads), loss

            def _iteration(critic_state, iter_key):
                permutation = jrandom.permutation(iter_key, target_LTN.shape[0])[:self.agent_config.NUM_BATCH
                                                                                  * self.minibatch_size]

                return jax.lax.scan(_minibatch, critic_state,
                                    permutation.reshape(self.agent_config.NUM_BATCH, self.minibatch_size))

            critic_state, critic_losses = jax.lax.scan(_iteration, critic_state,
                                                       jrandom.split(critic_key, self.agent_config.CRITIC_ITERATIONS))
            critic_state = critic_state.replace(target_params=utils.polyak_update(
                critic_state.target_params, critic_state.params, 1.0 - self.agent_config.TARGET_CRITIC_ALPHA))
            info["critic_loss"] = critic_losses[-1].mean()
            info["value_target_mean"] = target_LTN.mean()

        train_state = SHACTrainState(actor_state=actor_state,
                                     critic_state=critic_state,
                                     env_state_N=env_state_N,
                                     obs_NO=obs_NO)

        return train_state, info
