"""
Exact means and covariances of functions of a Gaussian input x ~ N(mean, cov), for PILCO. Each returns a gain in place
of the input-output covariance, cov(x, f(x)) = cov @ gain, so that gains chain through several functions
"""
import jax
import jax.numpy as jnp


def rbf_moments(centres_BP, beta_OB, lengthscale_OP, variance_O, mean_P, cov_PP):
    """
    f_o(x) = sum_b beta_ob k_o(x, centre_b) with RBF kernels
    """
    zeta_BP = centres_BP - mean_P
    eye = jnp.eye(mean_P.shape[0])

    def _mean(lengthscale_P, variance, beta_B):
        solved_BP = jnp.linalg.solve(cov_PP + jnp.diag(lengthscale_P ** 2), zeta_BP.T).T
        det = jnp.linalg.det(cov_PP / lengthscale_P ** 2 + eye)
        q_B = beta_B * variance / jnp.sqrt(det) * jnp.exp(-0.5 * (zeta_BP * solved_BP).sum(axis=1))

        return q_B.sum(), q_B @ solved_BP

    mean_O, gain_OP = jax.vmap(_mean)(lengthscale_OP, variance_O, beta_OB)

    scaled_OBP = zeta_BP / lengthscale_OP[:, None] ** 2
    log_k_OB = jnp.log(variance_O)[:, None] - 0.5 * (scaled_OBP * zeta_BP).sum(axis=-1)

    def _second(lengthscale_a_P, scaled_a_BP, log_k_a_B, lengthscale_b_P, scaled_b_BP, log_k_b_B):
        R_PP = cov_PP * (lengthscale_a_P ** -2 + lengthscale_b_P ** -2) + eye
        T_PP = jnp.linalg.solve(R_PP, cov_PP)
        left_BP = scaled_a_BP @ T_PP
        quad_BB = ((left_BP * scaled_a_BP).sum(axis=1)[:, None] + 2.0 * left_BP @ scaled_b_BP.T
                   + ((scaled_b_BP @ T_PP) * scaled_b_BP).sum(axis=1)[None, :])

        return jnp.exp(log_k_a_B[:, None] + log_k_b_B[None, :] + 0.5 * quad_BB) / jnp.sqrt(jnp.linalg.det(R_PP))

    def _pair(a, b):
        Q_BB = _second(lengthscale_OP[a], scaled_OBP[a], log_k_OB[a], lengthscale_OP[b], scaled_OBP[b], log_k_OB[b])

        return beta_OB[a] @ Q_BB @ beta_OB[b] - mean_O[a] * mean_O[b], Q_BB

    rows, cols = jnp.triu_indices(mean_O.shape[0], k=1)  # the covariance is symmetric

    var_O, Q_OBB = jax.vmap(_pair)(jnp.arange(mean_O.shape[0]), jnp.arange(mean_O.shape[0]))
    off_diagonal = jax.vmap(lambda a, b: _pair(a, b)[0])(rows, cols)

    cov_OO = jnp.diag(var_O).at[rows, cols].set(off_diagonal).at[cols, rows].set(off_diagonal)

    return mean_O, cov_OO, gain_OP.T, Q_OBB


def trig_moments(mean_P, cov_PP):
    var_P = jnp.diag(cov_PP)
    decay_P = jnp.exp(-0.5 * var_P)
    sin_P, cos_P = decay_P * jnp.sin(mean_P), decay_P * jnp.cos(mean_P)

    def _expected(sign):
        total_PP = mean_P[:, None] + sign * mean_P[None, :]
        decay_PP = jnp.exp(-0.5 * (var_P[:, None] + var_P[None, :] + 2.0 * sign * cov_PP))

        return decay_PP * jnp.sin(total_PP), decay_PP * jnp.cos(total_PP)

    (sin_sum_PP, cos_sum_PP), (sin_diff_PP, cos_diff_PP) = _expected(1.0), _expected(-1.0)
    sin_cos_PP = 0.5 * (sin_sum_PP + sin_diff_PP)
    second = jnp.block([[0.5 * (cos_diff_PP - cos_sum_PP), sin_cos_PP],
                        [sin_cos_PP.T, 0.5 * (cos_diff_PP + cos_sum_PP)]])
    mean = jnp.concatenate([sin_P, cos_P])

    return mean, second - jnp.outer(mean, mean), jnp.concatenate([jnp.diag(cos_P), -jnp.diag(sin_P)], axis=1)
