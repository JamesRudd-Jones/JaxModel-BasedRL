import jax
import jax.numpy as jnp

from project_name.agents.model_free.ERSAC.ERSAC import ERSACAgent


class VLITEAgent(ERSACAgent):
    """
    Based on ERSAC's actor-critic and reward ensemble. sigma(s, a) = min(UNCERTAINTY_SCALE * std, 1) is both the reward
    bonus and the per state-action entropy weight, -sum_a sigma(s, a) pi(a | s) log pi(a | s); the temperatures are set
    to sigma rather than learned, and the entropy is used for policy improvement only, so the critic learns lambda return
    """
    learns_tau = False

    def _sigma(self, train_state, obs_BO):
        return jnp.minimum(super()._sigma(train_state, obs_BO), 1.0)

    def _bonus(self, sigma_B, tau):
        return sigma_B

    def _value_entropy_weight(self, tau):
        return 0.0

    def _entropy_regulariser(self, pi, sigma_BC, tau):
        log_pi_BC = jax.nn.log_softmax(pi.logits)

        return -(sigma_BC * jnp.exp(log_pi_BC) * log_pi_BC).sum(axis=-1).mean()
