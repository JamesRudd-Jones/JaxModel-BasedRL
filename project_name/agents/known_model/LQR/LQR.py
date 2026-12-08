from bifurcagym import analysis
import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
from scipy import linalg

from project_name.agents.known_model.known_model_base import KnownModelBase


def lqr_gain(A, B, Q, R):
    """
    Infinite horizon discrete time LQR, u = -K x with K = (R + B'PB)^-1 B'PA and P from the Riccati equation
    """
    P = linalg.solve_discrete_are(A, B, Q, R)

    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class LQRAgent(KnownModelBase):
    """
    LQR / OGY about the env's target_obs, linearised once through generative_step with the zero action. OGY=False
    controls everywhere, OGY=True only within OGY_RADIUS of the target, zero action until the orbit wanders that close
    """

    def __init__(self, env, env_params, config):
        super().__init__(env, env_params, config)
        agent_config = self.agent_config

        self.control_radius = agent_config.OGY_RADIUS if agent_config.OGY else float("inf")

        u_star_A = analysis.zero_action(env, env_params)

        if hasattr(env, "normalise_action"):
            u_star_A = env.normalise_action(u_star_A, env_params)

        self.u_star_A = jnp.asarray(u_star_A, dtype=self.action_space.dtype)

        target_O = env.target_obs(env_params)

        if target_O is None:
            raise ValueError(f"{env.name} has no point target (target_obs is None), so LQR / OGY does not apply")

        self.free_O = jnp.isnan(target_O)  # dims the task leaves free are left out of the linear system
        self.target_O = jnp.nan_to_num(target_O)

        space = env.observation_space(env_params)
        periodic = getattr(env, "periodic_dim", None)
        self.periodic_O = jnp.zeros(self.obs_dim, dtype=bool) if periodic is None else jnp.asarray(periodic, dtype=bool)
        self.period_O = jnp.broadcast_to(jnp.asarray(space.high) - jnp.asarray(space.low), (self.obs_dim,))

        def next_obs(obs_O, action_A):
            return env.generative_step(action_A, obs_O, env_params, jrandom.key(0))[0]

        A = np.asarray(jax.jacfwd(next_obs, argnums=0)(self.target_O, self.u_star_A))
        B = np.asarray(jax.jacfwd(next_obs, argnums=1)(self.target_O, self.u_star_A))
        kept = ~np.asarray(self.free_O)
        K_AO = lqr_gain(A[np.ix_(kept, kept)],
                        B[kept],
                        agent_config.Q_SCALE * np.eye(kept.sum()),
                        agent_config.R_SCALE * np.eye(self.action_dim))
        self.K_AO = jnp.zeros((self.action_dim, self.obs_dim)).at[:, kept].set(K_AO)

    def create_train_state(self, key):
        return jnp.zeros(()), self.init_memory(self.config.NUM_ENVS)

    def deviation(self, obs_NO):
        dx_NO = obs_NO - self.target_O
        wrapped_NO = jnp.remainder(dx_NO + self.period_O / 2, self.period_O) - self.period_O / 2
        dx_NO = jnp.where(self.periodic_O, wrapped_NO, dx_NO)

        return jnp.where(self.free_O, 0.0, dx_NO)

    def policy(self, train_state, mem_state, obs_NO, env_state_N, key, deterministic=False):
        dx_NO = self.deviation(obs_NO)
        action_NA = self.u_star_A - dx_NO @ self.K_AO.T
        action_NA = jnp.clip(action_NA, self.action_space.low, self.action_space.high)
        near_N = jnp.linalg.norm(dx_NO, axis=-1) < self.control_radius
        action_NA = jnp.where(near_N[:, None], action_NA, self.u_star_A)

        return mem_state, action_NA.astype(self.action_space.dtype)
