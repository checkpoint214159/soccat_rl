# Moving PR 11 and PR 31 to the 68-input layout

For the owner of [soccat_rl PR 11](https://github.com/checkpoint214159/soccat_rl/pull/11) and
[MicroSocCat PR 31](https://github.com/clear-nus/MicroSocCat/pull/31), and for a coding agent doing the work.
Delete this file once both are merged.

**Merge order:** the issue #7 branch (`pr/issue-7-skill-framework`) into `soccat`, then PR 11, then PR 31.

**In short:** every SoCCat policy now has 68 inputs. Your existing models don't need retraining, only converting.
PR 11 needs one conflict fixed, two lines changed in the stairs task, and its combine scripts updated. PR 31 needs
two entries changed in `runtime/soccat.py`, converted models and a new submodule commit.

Line numbers refer to PR 11 at `162be1a` and PR 31 at `948b926`.

## What changed

Columns count from 0. Columns 0–56 (sensing and twist) are unchanged. Full reference: [obs_contract.md](obs_contract.md).

| Block (ONNX `observation_names`) | Old (67 or 69 inputs) | New (68 inputs) |
|---|---|---|
| twist (`command`) | 54–56 | 54–56 |
| head (`head_command`) | 57–60, 4 values | 57–58: neck_yaw, head_pitch |
| sit flag (`posture`) | borrowed: 61 in combined policies, 54 (forward speed) in the separate sit policy | 59 |
| get-up flag | borrowed: 62 | none, as in your `--no-flag` |
| body pose (`body_command`) | 61–66 | 60–65 |
| gait clock (`gait_clock`) | 67–68, Mimic walkers only | 66–67, every policy |

- The gait clock runs in every task, so a runtime should always run it. Never feed it zeros.
- `tasks/soccat_commands.py` gives a task these inputs. The velocity, Mimic, sit, get-up and rise tasks already
  use it, and your kick and stairs tasks get it through them.
- `make_sym_runner`, `SoccatSymRunner` and `SoccatClockSymRunner` are gone. Mirror loss is now set in the RL config.
- Take column numbers from the spec: `get_spec("soccat").obs_slice("posture").start`, not `59`.

## Converting models

```bash
python scripts/soccat_convert_layout.py old.onnx new.onnx                  # walkers, kick, get-up, v15-unasked
python scripts/soccat_convert_layout.py sit-crouch.onnx new.onnx --sit-from-vx
python scripts/soccat_convert_layout.py model_5498.pt new.pt               # walker, kick or get-up checkpoint
python scripts/soccat_convert_layout.py sitter.pt new.pt --sit-from-vx
python scripts/soccat_convert_layout.py combined.pt new.pt --sit-col 61    # a .pt doesn't record its sit flag
```

- The script checks that the new model gives the same actions as the old one, and writes nothing if it doesn't.
- `v15-all-in-one` is refused because it needs the get-up flag. Leave it as it is: the playground still runs old models.
- For a combined `.pt`, the script can't tell whether the policy needs a get-up flag. Don't convert the all-in-one's.
- Checkpoints with a sit flag lose their critic. They work as teachers or as `--init`, not for resuming normal training.
- **Not tested:** `.pt` conversion has only been run on made-up checkpoints, not on one of yours.

## PR 11 (soccat_rl)

1. **Merge the new `soccat` into the branch.** Expect one conflict, in the imports of
   `src/mjlab_microduck/tasks/soccat_mimic.py`. Keep `MetricsTermCfg` and drop `ObservationTermCfg`:

   ```python
   from mjlab.managers.metrics_manager import MetricsTermCfg
   ```

2. **Fix the stairs task** in `src/mjlab_microduck/tasks/__init__.py`. Git does not flag this one: without it, the
   import fails with `NameError: SoccatClockSymRunner`.

   ```python
   rl_cfg=_dc_replace(SoccatClockSymRlCfg, experiment_name="soccat_v15_stairs", run_name="soccat_v15_stairs"),
   runner_cls=MicroduckOnPolicyRunner,
   ```

   Change both lines. With only the runner changed, it trains without the mirror loss and gives no error.
   The kick task needs no change.

3. **Update `scripts/soccat_combine_skills.py`.** The issue #7 branch makes `train()` stop with a message, because the
   old columns would silently write into the body pose. `soccat_combine_walk_sit.py`, which it imports from, is done.
   - Remove that `raise SystemExit(...)`, `RISE`, and the code for training with a flag (`a.no_flag` is now always
     true, including in `Falls(...)` and `hold`). Also update the docstring.
   - Line 235: replace the `(69, 67, 67)` assert with `check_width(walker=walker, sitter=sitter, riser=riser)` from
     `soccat_combine_walk_sit`. Check `--backer` the same way if it is given.
   - Lines 293 and 397: remove the writes to `sobs[:, RISE]` and `last[:, RISE]`.
   - Line 309: the get-up teacher now takes all 68 inputs. Use `r = sobs.clone()`, and zero `SIT` as well as `TWIST`
     and `BODY`.
   - Lines 111–118: `new_student` recognises a network that already gets up by the spread of column `RISE`. It needs
     another marker, such as a key saved in the checkpoint. Don't test `SIT` instead: walk-and-sit networks match too.
   - Line 475: always write `{"gets_up_unasked": "1"}`.
   - Convert everything passed as `--init`, `--walker`, `--sitter`, `--riser`, `--backer` and `--walker-onnx`.

4. **Update `scripts/soccat_combine_rl.py`.** Line 63: `sobs[:, 54:63]` was twist, head, sit flag and get-up flag. It is
   now `sobs[:, 54:60]`. This changes the value network's width, so `--resume` can't continue an old `--ppo` checkpoint.
   Use it as `--init` without `--resume`.

5. **Before continuing an old run** (the stairs task continues the quiet-arms `model_5498.pt`), convert its checkpoint.

**Check it**

```bash
uv run --with pytest pytest tests/
uv run train Mjlab-Velocity-Stairs-SoCCat-V15 --env.scene.num-envs 64 --agent.max_iterations 5
uv run train Mjlab-BallKick-Flat-SoCCat-V15 --env.scene.num-envs 64 --agent.max_iterations 5
```

`tests/test_soccat_specs.py` checks the layout of every registered SoCCat task, including yours. Also do a short run of
`soccat_combine_skills.py`, with and without `--ppo`: no test covers it.

Already tried: steps 1 and 2 in a throwaway merge. All SoCCat tasks, including kick and stairs, had the right layout.
Not tried: steps 3 and 4, and training your two tasks.

## PR 31 (MicroSocCat)

1. **`runtime/soccat.py`, `NAMES` (line 52):** change the head to 2 values and add the sit flag:

   ```python
   "head_command": ("head_pose", 2), "posture": ("posture", 1),
   ```

   `pack.py` and `control.py` need no change. The sit column comes from the model's `sit_flag_obs`, which the converter
   and `export` write. After this change, `soccat push` refuses models that haven't been converted.

2. **Convert the models in `policies/soccat-v15/`**, keeping the file names: `main`, `stairs`, `kick`, `walk-quiet` (the
   runtime tests use it), `get-up`, and `sit-crouch` with `--sit-from-vx`. Leave `all-in-one.onnx` alone:
   `test_older_all_in_one_is_refused` needs it as it is.

3. **Update `policies/soccat-v15/manifest.json`** for each converted model:
   - `obs_len`: 68, and a new `sha256`. Keep `training.checkpoint_sha256`, which names the original checkpoint.
   - `command`: head has 2 values. For `main` and `sit-crouch`, the sit flag is now `posture`, not `body[0]` or `twist[0]`.
   - Every converted model has the `clock` input.
   - The top-level `obs_len` is 68 too. `all-in-one` keeps 69.

4. **Point the `soccat_rl` submodule** at the `soccat` commit that includes the merged PR 11, not at PR 11's old commit.

5. **Small text updates:** the input counts in `policies/packs.yaml` (line 24), and the "Observation layout" row in
   `docs/decisions.md`, which still says Open.

**Check it** on Linux or macOS (the runtime needs `termios`, which Windows lacks):

```bash
uv run --project soccat_rl --with pytest pytest runtime/tests
```

Already tried: with the change in step 1, the converted `main`, `stairs` and `kick` build a pack and pass its checks.
Converted `main`, `walk-quiet` and `sit-crouch` also matched the originals in the playground's simulation.
Not tried: the runtime's own tests, and a real robot.
