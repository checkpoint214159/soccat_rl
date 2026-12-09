# Policy evaluation (`scripts/eval_policy.py`)

Numbers for comparing runs and reward changes: every exported ONNX goes through the same scenario suite, on batched mjlab envs with the training physics, and comes out as a table, a report and a video.

```bash
# compare policies (writes results.json, results.md, results.csv, report.html, videos/)
uv run scripts/eval_policy.py run ours.onnx pack:microduck-baseline/velstand.onnx --out eval/ours-vs-velstand

# fast CPU smoke test: few envs, short scenarios
uv run scripts/eval_policy.py run ours.onnx --device cpu --quick --envs-per-group 2 --out /tmp/eval

# subsets, physics without domain randomisation, a different suite
uv run scripts/eval_policy.py run ours.onnx --only tracking,drift --dr nominal --suite scripts/eval_scenarios/microduck.yaml

# merge results from separate jobs (e.g. one per seed) into one report
uv run scripts/eval_policy.py report eval/s1/results.json eval/s2/results.json --out eval/seeds
```

On the SoC cluster, `tools/slurm/eval.sbatch` in the umbrella repo wraps this (`POLICIES=... OUT=... sbatch tools/slurm/eval.sbatch`). It skips the video battery by default, because rendering on the cluster nodes is slow (about 0.6 s per frame, 4 min per policy, against about 25 s on a laptop): render videos locally with `--only video --device cpu`.

## Policy specs

| Spec | Resolves to |
|---|---|
| `path/to/policy.onnx` | the file |
| `pack:<name>/<file>` | `../policies/.cache/<name>/<file>`, a pack fetched by the umbrella repo's `tools/fetch_pack.py` (`--pack-dir` to change) |
| `hf://<owner>/<repo>/<file>` | downloaded from the Hugging Face Hub |

Policies run through a batched torch copy of the ONNX graph (normaliser included). At load time it is compared with onnxruntime on 64 random inputs; above 1e-4 the script falls back to onnxruntime. `results.json` records the difference and the file's sha256 and ONNX metadata (task, checkpoint, run) as provenance.

## Environments

- `tracking`, `drift` and `stand` run in the suite's `task` (default `Mjlab-Velocity-Flat-MicroDuck`). `push` and `rise` run in `contact_task` (`Mjlab-VelStand-Flat-MicroDuck`): the walk model has collisions on the feet only, so a robot that falls there can never push itself up, and recovery would always read 0 %. The video renders from a separate single-env copy of `task`.
- All terminations are removed (falls are measured, not reset), as are pushes, prone spawns and their curricula. Commands are written into the command buffers every step, so they never resample.
- `--dr train` (default): the task's domain randomisation, with every remaining curriculum at its final stage, as in `velstand_bench.py`.
- `--dr nominal`: no randomisation events (mass, CoM, friction, armature, encoder bias). The BAM actuator still samples battery voltage per env, and the command delay stays: both are part of the policy's world.
- Every policy sees the same spawns, randomisation draws and push directions (the torch seed is reset before each battery).
- Policies trained with `MICRODUCK_PLASTIC_GEARS=1` must be evaluated with it set too.

## Batteries and metrics

Each group of `--envs-per-group` envs (default 32) holds one fixed command. Unless noted, means are over the envs that never fell, and over the window after `settle` seconds.

| Battery | Scenario | Metrics |
|---|---|---|
| `tracking` | 11 fixed `[vx, vy, wz]` commands for 10 s | achieved `vx`, `vy`, `wz`; `err_xy` = RMS of the xy velocity error; `err_wz` = mean absolute yaw-rate error; falls; `power_w`; `cost_of_transport`; `clearance_mm`; `slip_mm_s`; `action_rate` |
| `drift` | 0.2 m/s straight ahead for 20 s | `along_m`, `side_m` (+ = left, in the heading frame at the end of settle), `heading_deg` (unwrapped), and their absolute values |
| `stand` | zero twist, body-pose commands (roll/pitch ±10°, z −2 cm) | trunk roll, pitch, height and their change vs neutral (`d_*`), `wander_mm` (xy drift while standing), idle power, falls |
| `push` | 0.15 m/s, one horizontal shove of 0, 0.4, 0.8, 1.2 m/s at 2 s in a random direction | `fell_pct`, `recovered_of_fell_pct`, `up_at_end_pct` |
| `rise` | 6 spawn families (face-down, face-up, side; home or random joints), zero command, 12 s | `recovered_pct` (upright at the end), `never_rose_pct`, time to stand p50/p90 |
| `video` | one env following a command schedule (forward, left, right, turn, stop) | MP4 in `videos/`, embedded in `report.html` |

Definitions:

- **Fall:** trunk tilt above 60° (`fall_tilt_deg`). **Upright:** tilt below 30° and trunk above 8 cm.
- **falls_per_min:** falls divided by the minutes spent upright (an env stops counting once it falls). **survival_s:** mean time to the first fall, capped at the scenario length.
- **power_w:** Σ over joints of |actuator force × joint velocity|, i.e. mechanical power, not electrical. **cost_of_transport:** power / (mass × g × speed), only when moving faster than 3 cm/s.
- **clearance_mm:** mean swing apex of the foot sites (`feet_sites`) above their last stance height, one sample per step at touchdown.
- **slip_mm_s:** mean horizontal speed of a foot site while its contact sensor reports contact.
- **action_rate:** mean |a_t − a_{t−1}| over joints, in action units.

The summary row per policy averages tracking errors, power and clearance over the moving tracking groups (not `stand`), fall rate over all tracking groups, push falls over the pushed groups, and get-up over the six families.

## Reading the numbers

- These are sim numbers under the training distribution. A policy can pass and still fail the eye: watch the video too (AGENTS.md, "Measure before theorizing").
- Compare policies with the same suite sha, `--dr`, envs per group and seed; `report` warns when merged files differ.
- With 32 envs per group, a fall rate has a resolution of about 3 %. For decisions between close policies, raise `--envs-per-group` or merge several seeds.

## Weights & Biases (once the team project exists, #6)

`--wandb-project <name> [--wandb-entity <team>] [--wandb-group <experiment>]` logs one run per policy with `job_type=eval`:

- `eval/summary/*`: the summary row (also in the run summary, for the runs table)
- `eval/<battery>/<case>/<metric>`: every number in `results.json`
- `eval/tracking_table`: the tracking battery as a table; `eval/video`: the rollout
- config: the suite, `--dr`, seed, commit, and the ONNX provenance

Report template, to build once in the W&B UI and save as the team's template:

1. **Runs table** filtered to `job_type = eval`, grouped by `--wandb-group`, columns `eval/summary/xy_err`, `wz_err`, `fell_pct`, `drift_side_m`, `drift_heading_deg`, `push_fell_pct`, `rise_pct`, `power_w`.
2. **Bar charts** of the same summary metrics, one bar per run, for the experiment being compared.
3. **Tracking table** panel (`eval/tracking_table`) for the selected runs.
4. **Video** panel (`eval/video`) side by side.
5. A text block per report: what changed between the runs and the conclusion.

Until then, `report.html` is the shareable report.

## SoCCat

Copy `scripts/eval_scenarios/microduck.yaml`, then change `task` and `contact_task` to the SoCCat tasks, the command ranges to what SoCCat is trained on, and `feet_sites` / `feet_contact_sensor` if the names differ. The script reads joints, feet and mass from the env, so no code change is needed as long as the command terms keep the names `twist`, `head_pose` and `body_pose`.
