import jax.numpy as jnp

from project_name.agents.known_model.LQR.LQR import LQRAgent


class OGYAgent(LQRAgent):
    """
    LQR's control law only within OGY_RADIUS of the target, zero action until the chaotic orbit enters the range
    """

    def policy(self, train_state, mem_state, obs_NO, env_state_N, key, deterministic=False):
        dx_NO = self.deviation(obs_NO)
        near_N = jnp.linalg.norm(dx_NO, axis=-1) < self.agent_config.OGY_RADIUS
        action_NA = jnp.where(near_N[:, None], self.control(dx_NO), self.u_star_A)

        return mem_state, action_NA.astype(self.action_space.dtype)
