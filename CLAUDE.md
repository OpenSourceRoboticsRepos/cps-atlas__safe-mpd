# CLAUDE.md

Safe Model Predictive Diffusion (Safe MPD), ICRA 2026, arXiv:2512.06261. A training-free diffusion
planner in JAX: 20000 control sequences per denoising step are rolled out through the vehicle model and a
safety shield (backup policy: stop), then averaged with softmax weights. No network, no training.

## Architecture

- `mbd/planners/mbd_planner.py`: `MBDConfig` and `run_diffusion()` (the reverse process). JIT functions are
  kept in `_jit_function_cache`, whose key is only the environment class: call `clear_jit_cache()` after any
  change of configuration, obstacles or goal.
- `mbd/robots/`: `tt2d.py` (kinematic tractor-trailer, collision checks, shield, projection, guidance,
  reward), `acc_tt2d.py` (acceleration control), `kinematic_bicycle2d.py`, `n_trailer2d.py`.
- `mbd/envs/env.py`: obstacles of the parking and navigation cases.
- `tests/stat_mbd.py`: 100 random parking trials (Table I of the paper); `tests/test_mbd.py`: navigation
  example (opens a window); `tests/test_planners/run_tests.py`: scenario tests; `tests/tune_mbd.py`: Optuna.

Safety method: `enable_shielded_rollout_collision` / `_hitch` (Safe MPD), `enable_guidance`,
`enable_projection`, or all off (naive penalty).

## Docker

The upstream `Dockerfile` and `docker-compose.yml` are unchanged. The replication files are in `docker/osrr/`:

- `Dockerfile.demo`: layer on the upstream image (tests, non-root user); build and run commands in its header.
- `run_table1.py`: cells of Table I with the authors' own functions; saves all trajectories.
- `check_safety.py`: independent NumPy check of collisions, hitch angle and dynamics, and the comparison
  with the paper.
- `shield.patch`: four changes to the shield of `acc_tt2d`, applied to a copy in `/opt/patched` in the image (`run_demo.sh plans`).
- `check_shield.py`: tests the shield with random control sequences, without the planner (`run_demo.sh shield`, CPU).
- `run_demo.sh [demo|full]`: both steps; ends with `[demo] RESULT: PASS|FAIL`.
