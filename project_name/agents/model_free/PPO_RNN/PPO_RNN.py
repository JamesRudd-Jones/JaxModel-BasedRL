import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.model_free.PPO.PPO import PPOAgent, PPOTrainState, RunningStats
from project_name.agents.model_free.PPO_RNN.network import ActorCriticRNN
from project_name import utils


class PPO_RNNAgent(PPOAgent):
    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.network = ActorCriticRNN(action_dim=self.num_action_choices if self.discrete_action else self.action_dim,
                                      discrete=self.discrete_action,
                                      hidden_size=agent_config.HIDDEN_SIZE,
                                      gru_size=agent_config.GRU_SIZE,
                                      activation=agent_config.ACTIVATION,
                                      dtype=self.network_dtype)

        if config.NUM_ENVS % agent_config.NUM_MINIBATCHES != 0:
            raise ValueError(f"NUM_ENVS = {config.NUM_ENVS} does not split into {agent_config.NUM_MINIBATCHES} "
                             f"minibatches of whole sequences")

        self.envs_per_minibatch = config.NUM_ENVS // agent_config.NUM_MINIBATCHES

    def create_train_state(self, key):
        params = self.network.init(key,
                                   jnp.zeros((1, self.agent_config.GRU_SIZE), dtype=self.network_dtype),
                                   jnp.zeros((1, 1, self.obs_dim), dtype=self.network_dtype),
                                   jnp.zeros((1, 1), dtype=bool))
        train_state = PPOTrainState.create(apply_fn=self.network.apply,
                                           params=params,
                                           tx=self.tx,
                                           return_N=jnp.zeros(self.config.NUM_ENVS, dtype=self.float_dtype),
                                           reward_stats=RunningStats(mean=jnp.zeros((), dtype=self.float_dtype),
                                                                     var=jnp.ones((), dtype=self.float_dtype),
                                                                     count=jnp.asarray(1e-4, dtype=self.float_dtype)))

        return train_state, self.init_memory(self.config.NUM_ENVS)

    def init_memory(self, num_envs):
        mem_state = super().init_memory(num_envs)
        hstate_NH = jnp.zeros((num_envs, self.agent_config.GRU_SIZE), dtype=self.float_dtype)

        return utils.MemoryState(hstate=hstate_NH, extras={**mem_state.extras, "init_hstate": hstate_NH})

    def reset_memory(self, mem_state, done_N):
        return mem_state._replace(hstate=jnp.where(done_N[:, None], jnp.zeros_like(mem_state.hstate), mem_state.hstate))

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        hstate_NH, pi, value_1N = train_state.apply_fn(train_state.params, mem_state.hstate, obs_NO[None],
                                                       jnp.zeros((1, obs_NO.shape[0]), dtype=bool))
        raw_action = pi.mode() if deterministic else pi.sample(seed=key)

        extras = {"value": value_1N[0].astype(self.float_dtype),
                  "log_prob": pi.log_prob(raw_action)[0].astype(self.float_dtype),
                  "raw_action": raw_action[0].astype(self.raw_action_dtype),
                  "init_hstate": mem_state.hstate,
                  }

        return utils.MemoryState(hstate=hstate_NH.astype(self.float_dtype), extras=extras), self._env_action(raw_action[0])

    def _next_values(self, params, traj_batch_LN):
        num_steps, num_envs = traj_batch_LN.reward.shape
        hstate_BH = traj_batch_LN.mem_state.hstate.reshape(num_steps * num_envs, -1)
        next_obs_1BO = traj_batch_LN.next_obs.reshape(1, num_steps * num_envs, -1)
        _, _, value_1B = self.network.apply(params, hstate_BH, next_obs_1BO,
                                            jnp.zeros((1, num_steps * num_envs), dtype=bool))

        return value_1B.reshape(num_steps, num_envs)

    def _rollout_batch(self, traj_batch_LN, advantages_LN, targets_LN):
        batch_LN = super()._rollout_batch(traj_batch_LN, advantages_LN, targets_LN)
        reset_LN = jnp.concatenate([jnp.zeros_like(traj_batch_LN.done[:1]), traj_batch_LN.done[:-1]])

        return {**batch_LN, "init_hstate": traj_batch_LN.mem_state.extras["init_hstate"], "reset": reset_LN}

    def _minibatches(self, batch_LN, key):
        permutation = jrandom.permutation(key, self.config.NUM_ENVS)

        def _split(x):
            x = jnp.take(x, permutation, axis=1)
            x = x.reshape((x.shape[0], self.agent_config.NUM_MINIBATCHES, self.envs_per_minibatch) + x.shape[2:])

            return jnp.swapaxes(x, 0, 1)

        return jax.tree.map(_split, batch_LN)

    def _policy_value(self, params, minibatch):
        _, pi, value = self.network.apply(params, minibatch["init_hstate"][0], minibatch["obs"], minibatch["reset"])

        return pi, value
