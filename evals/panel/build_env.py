"""The simulator environment of the final PPO run, built by the trainer's own functions.

Copy of build_env() from the run's analysis tool (swarm_sim.py, which copied behind_probe3.build_env): it parses the
trainer's argv (ARGV_FILE, set by the caller), applies a pool override, and returns one training.pool_env PoolEnv with
the run's reward, observation noise, act delay and sim-to-real settings. Used by evals/panel/panel.py and demo/.
Run it under scripts/sim_env.sh (engine, CR_P0088 switches and site hooks of the run).
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
ARGV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env_argv.txt")


def _deep(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_env(seed, pool_json, self_ckpt):
    """(env, a, dt): one PoolEnv made by the trainer's own functions (copy of behind_probe3.build_env, own argv)."""
    import torch
    from training import ppo_pool as PP
    from training import ghost as G
    from training import reward as R
    from training import pool_env as PE
    from training import obs_noise, sim2real
    a = PP._parse(open(ARGV_FILE).read().split())
    over = _deep(json.loads(a.pool_override), pool_json)
    pool, _ = PP.build_pool(a.pool, over, a.clone_ckpt, a.clone_fallback)
    pool["self"]["ckpts"] = [{"path": self_ckpt, "name": "self_probe"}]
    init_blob = torch.load(os.path.join(REPO, a.init), map_location="cpu", weights_only=False)
    dt = int(a.decision_ticks or init_blob.get("decision_ticks") or 5)
    conv = PP.convert_constants(dt, a.gamma, a.gae_lambda, a.rollout_seconds, a.chunk_seconds,
                                a.rollout_steps, a.chunk_steps)
    spec = R.RewardSpec(**dict(G.DEFAULT_SPEC, gamma=conv["gamma"]))
    R.install_reward(spec)
    spec = {k: v for k, v in spec.as_dict().items() if k != "c_leak"}
    board = obs_noise.cli_spec("default", a.obs_noise_scale, hp_live=bool(a.board_hp_live))
    extra = {"obs_v2_noise": PP.tail_noise_spec(a, init_blob.get("names") or "spells")}
    s2r = sim2real.cli_spec(a.sim2real, a.sim2real_scale, a.sim2real_only, a.sim2real_off, elixir_est=True)
    s2r = dict(s2r, elixir_est_share=float(a.sim2real_elixir_est_share), publish_clean=True)
    s2r = dict(s2r, scale_range=sim2real.widened(s2r["scale_range"], 1.0))
    extra["sim2real"] = s2r
    env = PE.make_pool_env(seed, pool=pool, spec=spec, act_delay=PP.parse_delay(a.act_delay), obs_noise=board,
                           decision_ticks=dt, **extra)()
    return env, a, dt
