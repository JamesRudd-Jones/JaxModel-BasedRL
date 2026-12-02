"""
Gamma study analysis (PLAN.md): does the best effective horizon H* = 1 / (1 - gamma*) track each env's time scale?

    python -m project_name.studies.gamma_study --results_dir checkpoints/gamma_study_milk

For every env it rebuilds the env each run used (from the run's saved config) and computes its characteristic time
T_c in steps: the Lyapunov time 1 / lambda_1 under zero control when the leading exponent is positive beyond 3
standard errors, otherwise the local instability time 1 / log|mu_max| of one step at the zero observation (the upright
target for Pendulum and CartPole). Scores are the mean final eval return over seeds, normalised per env so random
actions score 0 and the best gamma 1. It then fits H* = k T_c over the chaotic envs and saves a table and two figures.
"""

import json
import logging
from pathlib import Path
import sys

from absl import app
from absl import flags
import bifurcagym
from bifurcagym import analysis
import jax
import jax.numpy as jnp
import jax.random as jrandom
import matplotlib
import numpy as np
from scipy import stats

from project_name import evaluation


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


_RESULTS_DIR = flags.DEFINE_string("results_dir", "checkpoints/gamma_study_milk", "Fetched study results")
_AGENT_TYPE = flags.DEFINE_string("agent_type", "PPO", "Agent whose runs are analysed")
_LYAPUNOV_STEPS = flags.DEFINE_integer("lyapunov_steps", 20_000, "Steps for the leading Lyapunov exponent")
_REFERENCE_EPISODES = flags.DEFINE_integer("reference_episodes", 32, "Episodes for the random anchor")


# # # Loading
########################################################################################################################
def load_runs(results_dir: Path, agent_type: str) -> list[dict]:
    """One dict per run: env, gamma, seed, final and mean-over-evals scores, and the config it ran with"""
    runs = []
    for npz_path in sorted(results_dir.glob(f"*/{agent_type}/*/seed*.npz")):
        config = json.loads(npz_path.with_suffix(".json").read_text())["config"]
        returns_VE = np.load(npz_path)["eval_returns_VE"]
        runs.append({"env": config["ENV_NAME"],
                     "gamma": float(config["AGENT_CONFIG"]["GAMMA"]),
                     "seed": int(config["SEED"]),
                     "final": float(returns_VE[-1].mean()),
                     "mean_over_evals": float(returns_VE[1:].mean()) if len(returns_VE) > 1 else np.nan,
                     "config": config,
                     })

    if not runs:
        raise FileNotFoundError(f"No {agent_type} results under {results_dir}")

    return runs


def make_env(config: dict):
    return bifurcagym.make(config["ENV_NAME"],
                           cont_state=config["CONT_STATE"],
                           cont_action=config["CONT_ACTION"],
                           **config.get("ENV_KWARGS", {}))


# # # Time scales and anchors
########################################################################################################################
def local_instability_steps(env, params) -> float:
    """1 / log|mu_max| of the one step map's Jacobian at the zero observation, inf if it does not grow there"""
    zero_action = analysis.zero_action(env, params)
    obs_dim = env.observation_space(params).shape[0]

    def next_obs(obs):
        state = env.get_state(obs, params)
        return env.step_env(zero_action, state, params, jrandom.key(0))[0]

    jacobian = jax.jacfwd(next_obs)(jnp.zeros(obs_dim))
    growth = float(np.log(np.max(np.abs(np.linalg.eigvals(np.asarray(jacobian))))))

    return 1.0 / growth if growth > 0 else np.inf


def env_stats(config: dict, lyapunov_steps: int, reference_episodes: int) -> dict:
    env, params = make_env(config)
    _, state = env.reset(params, jrandom.key(0))
    spectrum = analysis.lyapunov_spectrum(env, params, state, n_steps=lyapunov_steps, n_transient=lyapunov_steps // 10,
                                          n_exponents=1)
    lambda_1, stderr = float(spectrum.per_step[0]), float(spectrum.stderr[0])
    chaotic = spectrum.finite and lambda_1 > 3 * stderr

    if chaotic:
        time_scale, kind = 1.0 / lambda_1, "lyapunov"
    else:
        time_scale, kind = local_instability_steps(env, params), "local instability"

    anchors = evaluation.reference_baselines(env, params, n_episodes=reference_episodes)

    return {"lambda_1": lambda_1,
            "lambda_1_stderr": stderr,
            "chaotic": bool(chaotic),
            "time_scale_steps": time_scale,
            "time_scale_kind": kind,
            "max_steps": analysis.max_steps_in_ep(env, params),
            "random_return": anchors.random,
            "zero_return": anchors.zero,
            }


def cached_env_stats(runs: list[dict], cache_path: Path, lyapunov_steps: int, reference_episodes: int) -> dict:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for env_name in sorted({run["env"] for run in runs}):
        if env_name not in cache:
            logging.info(f"Computing time scale and anchors for {env_name}")
            config = next(run["config"] for run in runs if run["env"] == env_name)
            cache[env_name] = env_stats(config, lyapunov_steps, reference_episodes)
            cache_path.write_text(json.dumps(cache, indent=2))

    return cache


# # # Summaries and fit
########################################################################################################################
def summarise(runs: list[dict], stats_by_env: dict, score: str = "final") -> dict:
    """Per env: gammas, horizons, mean and standard error of the normalised score over seeds, and the best horizon"""
    summary = {}
    for env_name in sorted({run["env"] for run in runs}):
        env_runs = [run for run in runs if run["env"] == env_name]
        gammas = np.array(sorted({run["gamma"] for run in env_runs}))
        scores = [np.array([run[score] for run in env_runs if run["gamma"] == gamma]) for gamma in gammas]
        means = np.array([s.mean() for s in scores])
        sems = np.array([s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan for s in scores])

        lower = stats_by_env[env_name]["random_return"]
        upper = means.max()
        # dividing by the absolute gap keeps the ordering when even the best gamma is below random, then the best
        # sits at -1 and the env is flagged as not learnt and left out of the fit
        gap = abs(upper - lower) if upper != lower else np.nan
        normalised = (means - lower) / gap
        normalised_sem = sems / gap
        best = int(np.argmax(means))
        # horizons whose mean is within one standard error of the best, the band the data cannot separate
        near_best = means >= means[best] - np.nan_to_num(sems[best])

        horizons = 1.0 / (1.0 - gammas)
        summary[env_name] = {"gammas": gammas,
                             "horizons": horizons,
                             "num_seeds": [len(s) for s in scores],
                             "normalised": normalised,
                             "normalised_sem": normalised_sem,
                             "best_horizon": float(horizons[best]),
                             "learnt": bool(upper > lower),  # the best gamma beats random actions
                             "near_best_horizons": (float(horizons[near_best].min()), float(horizons[near_best].max())),
                             }

    return summary


def fit_k(summary: dict, stats_by_env: dict) -> dict:
    """H* = k T_c by least squares on log H* - log T_c over the learnt chaotic envs, plus Spearman's rank correlation"""
    chaotic = [env for env in summary if stats_by_env[env]["chaotic"] and summary[env]["learnt"]
               and np.isfinite(stats_by_env[env]["time_scale_steps"])]
    if len(chaotic) < 2:
        return {"k": np.nan, "spread_decades": np.nan, "spearman_rho": np.nan, "spearman_p": np.nan, "envs": chaotic}

    log_ratio = np.array([np.log10(summary[env]["best_horizon"] / stats_by_env[env]["time_scale_steps"])
                          for env in chaotic])
    rho, p_value = stats.spearmanr([stats_by_env[env]["time_scale_steps"] for env in chaotic],
                                   [summary[env]["best_horizon"] for env in chaotic])

    return {"k": float(10 ** log_ratio.mean()),
            "spread_decades": float(log_ratio.std(ddof=1)),
            "spearman_rho": float(rho),
            "spearman_p": float(p_value),
            "envs": chaotic,
            }


# # # Output
########################################################################################################################
def table(summary: dict, stats_by_env: dict) -> str:
    lines = [f"{'env':20s} {'T_c (steps)':>11s} {'kind':>17s} {'H*':>6s} {'near-best H':>13s} {'H*/T_c':>8s} "
             f"{'seeds':>6s} {'learnt':>6s}"]
    for env, s in sorted(summary.items(), key=lambda item: stats_by_env[item[0]]["time_scale_steps"]):
        time_scale = stats_by_env[env]["time_scale_steps"]
        lines.append(f"{env:20s} {time_scale:11.4g} {stats_by_env[env]['time_scale_kind']:>17s} "
                     f"{s['best_horizon']:6.0f} {s['near_best_horizons'][0]:6.0f}-{s['near_best_horizons'][1]:<6.0f} "
                     f"{s['best_horizon'] / time_scale:8.3g} {min(s['num_seeds']):>3d}-{max(s['num_seeds']):<2d} "
                     f"{'yes' if s['learnt'] else 'NO':>6s}")
    return "\n".join(lines)


def plot_curves(summary: dict, stats_by_env: dict, path: Path):
    envs = sorted(summary, key=lambda env: stats_by_env[env]["time_scale_steps"])
    cols = min(len(envs), 3)
    rows = int(np.ceil(len(envs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False, sharey=True)

    for ax, env in zip(axes.flat, envs, strict=False):  # spare axes past the last env are hidden below
        s = summary[env]
        ax.errorbar(s["horizons"], s["normalised"], yerr=s["normalised_sem"], marker="o", capsize=3)
        time_scale = stats_by_env[env]["time_scale_steps"]
        if np.isfinite(time_scale):
            ax.axvline(time_scale, color="grey", linestyle="--", label=f"T_c = {time_scale:.3g}")
            ax.legend(fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_title(env, fontsize=10)
        ax.set_xlabel("horizon 1 / (1 - gamma)")
    for ax in axes[:, 0]:
        ax.set_ylabel("normalised final return")
    for ax in list(axes.flat)[len(envs):]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_best_vs_time_scale(summary: dict, stats_by_env: dict, fit: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for env, s in summary.items():
        time_scale = stats_by_env[env]["time_scale_steps"]
        if not np.isfinite(time_scale):
            continue
        low, high = s["near_best_horizons"]
        marker = "o" if stats_by_env[env]["chaotic"] else "s"
        ax.errorbar(time_scale, s["best_horizon"], yerr=[[s["best_horizon"] - low], [high - s["best_horizon"]]],
                    marker=marker, capsize=3, linestyle="none",
                    markerfacecolor=None if s["learnt"] else "none")  # hollow when below random, not in the fit
        ax.annotate(env.removesuffix("-v0"), (time_scale, s["best_horizon"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")

    if np.isfinite(fit["k"]):
        grid = np.logspace(-0.5, 3.5, 50)
        ax.plot(grid, fit["k"] * grid, color="grey", linestyle="--", label=f"H* = {fit['k']:.2g} T_c")
        ax.legend(fontsize=8)

    ax.set_xscale("log")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("characteristic time T_c (steps)")
    ax.set_ylabel("best horizon H* (steps)")
    ax.set_title("circles chaotic (Lyapunov time), squares local instability, hollow not learnt", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(_):
    results_dir = Path(_RESULTS_DIR.value)
    out_dir = results_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(results_dir, _AGENT_TYPE.value)
    logging.info(f"Loaded {len(runs)} runs over {len({run['env'] for run in runs})} envs")
    stats_by_env = cached_env_stats(runs, out_dir / "env_stats.json", _LYAPUNOV_STEPS.value, _REFERENCE_EPISODES.value)

    report = []
    for score in ("final", "mean_over_evals"):
        summary = summarise(runs, stats_by_env, score)
        fit = fit_k(summary, stats_by_env)
        report += [f"== score: {score}", table(summary, stats_by_env),
                   f"fit over {fit['envs']}: k = {fit['k']:.3g} (log10 spread {fit['spread_decades']:.2f} decades), "
                   f"Spearman rho = {fit['spearman_rho']:.2f} (p = {fit['spearman_p']:.2g})", ""]
        plot_curves(summary, stats_by_env, out_dir / f"curves_{score}.png")
        plot_best_vs_time_scale(summary, stats_by_env, fit, out_dir / f"best_horizon_vs_time_scale_{score}.png")

    (out_dir / "report.txt").write_text("\n".join(report))
    print("\n".join(report))
    logging.info(f"Saved the report and figures to {out_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    app.run(main)
