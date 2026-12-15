import copy

import jax
import jax.numpy as jnp
import jax.random as jrandom

from project_name.agents.model_based.PETS.PETS import PETSAgent
from project_name import planners, utils


class TIPAgent(PETSAgent):
    """
    TIP: explores with the action sequence expected to tell the most about the optimal trajectory, which is sampled by
    running MPC on functions drawn from a GP posterior. Evaluated as MPC on the posterior mean. Uses the env's own
    reward as PETS does. Doesn't work with partially observable envs!
    """

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        eig_config = copy.deepcopy(agent_config)
        eig_config.HORIZON = agent_config.EIG_HORIZON
        self.eig_planner = planners.make_planner(eig_config, env, env_params, self.action_dim, self.action_space)

        path_length = min(agent_config.PATH_LENGTH, int(env.max_steps(env_params)))
        self.num_plans = max(path_length // agent_config.ACTIONS_PER_PLAN, 1)

        space = env.observation_space(env_params)
        self.obs_low_O = jnp.broadcast_to(jnp.asarray(space.low), (self.obs_dim,))
        self.obs_high_O = jnp.broadcast_to(jnp.asarray(space.high), (self.obs_dim,))

    @staticmethod
    def adjust_run_config(config):
        config.NUM_ENVS = 1
        config.NUM_INNER_STEPS = 1  # the GP sees every transition before the next action is planned

        return config

    def init_memory(self, num_envs):
        return utils.MemoryState(hstate=jnp.zeros((num_envs, 1)),
                                 extras={"mean": self.planner.init_mean(num_envs),
                                         "eig_mean": self.eig_planner.init_mean(num_envs)})

    def reset_memory(self, mem_state, done_N):
        return mem_state._replace(extras={
            "mean": self.planner.reset_mean(mem_state.extras["mean"], done_N),
            "eig_mean": self.eig_planner.reset_mean(mem_state.extras["eig_mean"], done_N)})

    def _step(self, delta_fn, obs_BO, action_BA):
        nobs_BO = self.env.apply_delta_obs(obs_BO, delta_fn(jnp.concatenate([obs_BO, action_BA], axis=-1)),
                                           self.env_params)

        def _reward_and_done(action_A, obs_O, nobs_O):
            return self.env.reward_and_done_function(action_A,
                                                     self.env.get_state(obs_O, self.env_params),
                                                     self.env.get_state(nobs_O, self.env_params),
                                                     self.env_params)

        return nobs_BO, *jax.vmap(_reward_and_done)(action_BA, obs_BO, nobs_BO)

    def _function_returns(self, delta_fn, obs_O, actions_BSA):
        def _rollout_step(carry, action_BA):
            obs_BO, alive_B, total_B = carry
            nobs_BO, reward_B, terminated_B = self._step(delta_fn, obs_BO, action_BA)

            return (nobs_BO, alive_B & ~terminated_B, total_B + jnp.where(alive_B, reward_B, 0.0)), None

        batch = actions_BSA.shape[0]
        carry = (jnp.broadcast_to(obs_O, (batch, self.obs_dim)), jnp.ones(batch, dtype=bool), jnp.zeros(batch))
        (_, _, total_B), _ = jax.lax.scan(_rollout_step, carry, jnp.swapaxes(actions_BSA, 0, 1))

        return jnp.where(jnp.isfinite(total_B), total_B, -jnp.inf)

    def _returns(self, model_state, obs_O, actions_BSA, key):
        return self._function_returns(lambda x_BOPA: self.model.predict_mean(model_state, x_BOPA), obs_O, actions_BSA)

    def _draw(self, model_state, key):
        sample_fn = self.model.sample_functions(model_state, 1, key)

        return lambda x_BOPA: sample_fn(x_BOPA)[..., 0]

    def _optimal_path(self, model_state, key):
        function_key, reset_key, plan_key = jrandom.split(key, 3)
        delta_fn = self._draw(model_state, function_key)
        num_actions = self.agent_config.ACTIONS_PER_PLAN

        def _act(carry, action_A):
            obs_O, alive = carry
            nobs_1O, _, terminated_1 = self._step(delta_fn, obs_O[None], action_A[None])
            inside = jnp.all((obs_O >= self.obs_low_O) & (obs_O <= self.obs_high_O))

            return (nobs_1O[0], alive & ~terminated_1[0]), (jnp.concatenate([obs_O, action_A]), alive & inside)

        def _plan(carry, step_key):
            obs_O, alive, mean_SA = carry
            _, mean_SA, info = self.planner.plan(lambda actions, k: self._function_returns(delta_fn, obs_O, actions),
                                                 mean_SA, step_key)

            (obs_O, alive), path = jax.lax.scan(_act, (obs_O, alive), info["best_sequence"][:num_actions])

            tail_SA = jnp.broadcast_to(self.planner.u_star_A, (num_actions - 1, self.action_dim))

            return (obs_O, alive, jnp.concatenate([mean_SA[num_actions - 1:], tail_SA])), path

        start_O, _ = self.env.reset(self.env_params, reset_key)
        carry = (start_O, jnp.array(True), self.planner.init_mean(1)[0])
        _, (x_LSOPA, valid_LS) = jax.lax.scan(_plan, carry, jrandom.split(plan_key, self.num_plans))

        return x_LSOPA.reshape(-1, x_LSOPA.shape[-1]), valid_LS.reshape(-1)

    def _information_gain(self, model_state, paths_U, obs_O, actions_BSA, function_key):
        def _visited(key):
            delta_fn = self._draw(model_state, key)

            def _rollout_step(obs_BO, action_BA):
                return self._step(delta_fn, obs_BO, action_BA)[0], jnp.concatenate([obs_BO, action_BA], axis=-1)

            _, x_SBOPA = jax.lax.scan(_rollout_step, jnp.broadcast_to(obs_O, (actions_BSA.shape[0], self.obs_dim)),
                                      jnp.swapaxes(actions_BSA, 0, 1))

            return jnp.swapaxes(x_SBOPA, 0, 1)

        def _gain(x_SOPA):
            prior = self.model.joint_entropy(model_state, model_state.inputs_BOPA, model_state.chol_OBB, x_SOPA)
            given_path_U = jax.vmap(lambda path: self.model.joint_entropy(model_state, *path, x_SOPA))(paths_U)

            return prior - given_path_U.mean()

        x_UBSOPA = jax.vmap(_visited)(jrandom.split(function_key, self.agent_config.NUM_FUNCTIONS))
        gain_B = jax.vmap(jax.vmap(_gain))(x_UBSOPA).mean(axis=0)

        return jnp.where(jnp.isfinite(gain_B), gain_B, -jnp.inf)

    def act(self, train_state, mem_state, obs_NO, key, deterministic=False):
        eig_mean_NSA = mem_state.extras["eig_mean"]

        if deterministic:
            mem_state, action_NA = super().act(train_state, mem_state, obs_NO, key, deterministic)

            return mem_state._replace(extras={**mem_state.extras, "eig_mean": eig_mean_NSA}), action_NA

        model_state = train_state.model_state

        def _explore(_):
            return jrandom.uniform(key, (obs_NO.shape[0], self.action_dim), minval=self.planner.low_A,
                                   maxval=self.planner.high_A), eig_mean_NSA

        def _plan(_):
            path_key, function_key, plan_key = jrandom.split(key, 3)
            x_ULOPA, valid_UL = jax.vmap(self._optimal_path, in_axes=(None, 0))(
                model_state, jrandom.split(path_key, self.agent_config.NUM_PATHS))
            paths_U = jax.vmap(self.model.add_inputs, in_axes=(None, 0, 0))(model_state, x_ULOPA, valid_UL)

            def _plan_one(obs_O, mean_SA, one_key):
                def _objective(actions_BSA, _):
                    return self._information_gain(model_state, paths_U, obs_O, actions_BSA, function_key)

                action_A, mean_SA, _ = self.eig_planner.plan(_objective, mean_SA, one_key)

                return action_A, mean_SA

            return jax.vmap(_plan_one)(obs_NO, eig_mean_NSA, jrandom.split(plan_key, obs_NO.shape[0]))

        warming_up = train_state.env_steps < self.agent_config.LEARNING_STARTS
        action_NA, eig_mean_NSA = jax.lax.cond(warming_up, _explore, _plan, None)

        return (mem_state._replace(extras={**mem_state.extras, "eig_mean": eig_mean_NSA}),
                action_NA.astype(self.action_space.dtype))
